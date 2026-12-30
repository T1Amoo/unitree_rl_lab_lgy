"""Estimate six shared L/R actuator models using official PACE fixed-base replays."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools/w1196_pace'), str(ROOT / 'tools/w1196_v8')]
from protocol import NAMES
from retest_data import digest, write, weights
from composed_fit_data import load_records as composed
from r1_supplement_data import load_records as supplement, balanced_scores as r1_scores
from fit_batch_data import pack_recordings
from isaaclab.app import AppLauncher

DATA = ROOT / 'reports/w1196_v8_20261109'
COMPOSED = DATA / 'all12_dataset/manifest.json'
SUPPLEMENT = DATA / 'r1_weighted_dataset_visc3/manifest.json'
PREVIOUS = ROOT / 'deploy/policies/w1196_walk_v8_flat_49500/pace_parameters.json'
FIELDS = ['armature', 'viscous_friction', 'static_dynamic_friction', 'command_delay_steps']
POP = 8
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(exist_ok=True, parents=True)
app = AppLauncher(args).app

import torch
from scipy.optimize import lsq_linear
from pxr import Usd, UsdPhysics
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnv
from pace_sim2real import PaceCfg, PaceSim2realEnvCfg, PaceSim2realSceneCfg
from pace_sim2real.utils import PaceDCMotor
from unitree_rl_lab.assets.robots.w1196.w1196_cfg import W1196_CFG
from unitree_rl_lab.tasks.locomotion.robots.w1196_v5.body_env_cfg import official_actuators

torch.set_num_threads(1)
prior = json.loads(PREVIOUS.read_text())
contract = json.loads(COMPOSED.read_text())['contract']
source_hashes = {str(path.relative_to(ROOT)): digest(path) for path in (COMPOSED, SUPPLEMENT, PREVIOUS)}
source_hashes[str(Path(__file__).resolve().relative_to(ROOT))] = digest(Path(__file__))
assert prior['official_actuator_sha256'] == digest(Path(inspect.getfile(PaceDCMotor)))
assert all(digest(ROOT / path) == expected for path, expected in contract['hashes'].items() if path.endswith('.usd'))
old = np.array([[prior['joints'][name][key] for key in FIELDS] for name in NAMES])
bounds_low = np.tile([1e-5, 0., 0., 0.], (6, 1))
bounds_high = np.tile([.2, 3., 2., 6.], (6, 1))
bounds_high[5, 0] = .02


def load_clips(role):
    clips = []
    for name in NAMES:
        loader, path = (supplement, SUPPLEMENT) if name == 'R1' else (composed, COMPOSED)
        for entry, data in loader(path, name, role):
            assert data['dataset_use'] == role
            clips.append(({**entry, 'manifest_used': str(path.relative_to(ROOT))}, data))
    assert len({e['raw_sha256'] for e, _ in clips}) == len(clips)
    assert len(clips) == (231 if role == 'fit' else 48)
    return clips


def joint_weights(clips, role):
    result = np.empty(len(clips))
    for name in NAMES:
        ids = [i for i, (e, _) in enumerate(clips) if e['joint'] == name]
        entries = [clips[i][0] for i in ids]
        if name == 'R1' and role == 'fit':
            w = r1_scores(torch.eye(len(ids)), entries, joint_order=[name])[0]
        else:
            w = weights(entries)
        result[ids] = w.numpy()
        assert np.isclose(result[ids].sum(), 1.)
    return result


def create_env(capacity):
    robot = W1196_CFG.copy()
    robot.prim_path = '{ENV_REGEX_NS}/Robot'
    robot.articulation_root_prim_path = '/base'
    robot.actuators = official_actuators(prior['joints'], max_delay=6)
    for name, motor in robot.actuators.items():
        envelope = prior['torque_speed_envelope']['groups']['small' if name.endswith('6') else 'large']
        assert (motor.effort_limit, motor.velocity_limit) == (envelope['effort_limit'], envelope['velocity_limit'])
        motor.saturation_effort = envelope['saturation_effort']

    @sim_utils.clone
    def spawn(prim_path, cfg, translation=None, orientation=None):
        prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation)
        stage = prim.GetStage()
        path = prim.GetPath().AppendPath('base/base')
        base = stage.GetPrimAtPath(path)
        assert base.HasAPI(UsdPhysics.RigidBodyAPI)
        for item in Usd.PrimRange(prim):
            if item != base and item.HasAPI(UsdPhysics.ArticulationRootAPI):
                item.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        UsdPhysics.ArticulationRootAPI.Apply(base)
        sim_utils.modify_articulation_root_properties(str(path), cfg.articulation_props.replace(fix_root_link=True), stage)
        return prim

    robot.spawn.func = spawn
    robot.init_state = ArticulationCfg.InitialStateCfg(
        pos=(0., 0., 1.2), joint_pos=dict(zip(['joint_' + n for n in NAMES], contract['default_joint_pos'])),
        joint_vel={'.*': 0.})
    scene = PaceSim2realSceneCfg(robot=robot, num_envs=capacity * POP, env_spacing=2.5)
    scene.sky_light.spawn = sim_utils.DomeLightCfg(intensity=500.)
    pace = PaceCfg(robot_name='w1196_shared_lr', data_dir='', joint_order=['joint_' + n for n in NAMES],
                   bounds_params=torch.zeros(49, 2))
    cfg = PaceSim2realEnvCfg(scene=scene, sim2real=pace)
    cfg.scene.robot.spawn.articulation_props.fix_root_link = None
    cfg.seed = 42
    cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = .005, 1, 100000
    cfg.sim.device = args.device
    return ManagerBasedRLEnv(cfg=cfg)


@torch.inference_mode()
def replay(env, clips, candidates, stage, role, *, collect_residuals=False):
    """Every candidate is a whole robot, with all fitted pairs installed together."""
    dev = env.device
    art = env.scene['robot']
    assert art.is_fixed_base and all(type(m) is PaceDCMotor for m in art.actuators.values())
    pack = pack_recordings(clips, dev)
    n = len(clips)
    capacity = env.num_envs // POP
    active = torch.tensor([NAMES.index(e['joint']) for e, _ in clips], device=dev)
    clip = torch.arange(capacity, device=dev).clamp_max(n-1).repeat_interleave(POP)
    variant = torch.arange(POP, device=dev).repeat(capacity)
    rows = torch.arange(env.num_envs, device=dev)
    ids = torch.tensor([art.joint_names.index('joint_'+name) for name in NAMES], device=dev)
    actual_joint = ids[active[clip]]
    values = torch.as_tensor(candidates, dtype=torch.float32, device=dev)[variant]
    env.reset()
    pose = torch.cat((env.scene.env_origins + torch.tensor([0., 0., 1.2], device=dev), pack['quaternion'][clip]), 1)
    art.write_root_pose_to_sim(pose, env_ids=rows)
    art.write_joint_armature_to_sim(values[:, :, 0], joint_ids=ids, env_ids=rows)
    art.write_joint_viscous_friction_coefficient_to_sim(values[:, :, 1], joint_ids=ids, env_ids=rows)
    art.write_joint_dynamic_friction_coefficient_to_sim(0., joint_ids=ids, env_ids=rows)
    art.write_joint_friction_coefficient_to_sim(values[:, :, 2], joint_ids=ids, env_ids=rows)
    art.write_joint_dynamic_friction_coefficient_to_sim(values[:, :, 2], joint_ids=ids, env_ids=rows)
    initial = pack['initial'][clip]
    art.write_joint_state_to_sim(initial, pack['velocity'][clip], joint_ids=ids, env_ids=rows)
    art.set_joint_position_target(initial, joint_ids=ids)
    art.set_joint_velocity_target(torch.zeros_like(initial), joint_ids=ids)
    art.set_joint_effort_target(torch.zeros_like(initial), joint_ids=ids)
    env.scene.write_data_to_sim()
    for j, name in enumerate(NAMES):
        motor = art.actuators[name]
        motor.update_time_lags(values[:, j, 3].to(torch.int32))
        motor.reset(rows)
    torch.testing.assert_close(art.root_physx_view.get_dof_armatures().to(dev)[:, ids], values[:, :, 0])
    length = pack['target'].shape[1]
    sample = torch.zeros((n, length), device=dev)
    for i, (_, data) in enumerate(clips):
        count = pack['lengths'][i]
        sample[i, :count] = torch.as_tensor(data.get('fit_sample_weights', np.ones(count)), device=dev)
    sample /= sample.sum(1, keepdim=True)
    loss = torch.zeros((n, POP), device=dev)
    residuals = torch.empty((n, POP, length), device=dev) if collect_residuals else None
    actions = torch.empty((env.num_envs, 12), device=dev)
    measured = pack['measured'][torch.arange(n, device=dev), :, active]
    started = time.time()
    for k in range(length):
        error = art.data.joint_pos[rows, actual_joint].reshape(capacity, POP)[:n] - measured[:, k, None]
        weight = sample[:, k, None]
        loss += error.square() * weight
        if collect_residuals:
            residuals[:, :, k] = error * weight.sqrt()
        actions[:, ids] = pack['target'][clip, k]
        _, _, terminated, truncated, _ = env.step(actions)
        if k % 1000 == 0:
            assert not (terminated.any() or truncated.any())
            write(out / 'progress.json', dict(stage=stage, step=k, steps=length, stage_elapsed_s=time.time()-started))
    torch.testing.assert_close(art.root_physx_view.get_root_transforms()[:, :3], pose[:, :3], rtol=0, atol=2e-4)
    assert torch.isfinite(loss).all()
    per = loss.cpu().numpy()
    w = joint_weights(clips, role)
    names = np.array([e['joint'] for e, _ in clips])
    side_scores = np.stack([(per[names == name] * w[names == name, None]).sum(0) for name in NAMES])
    return side_scores, per, residuals.cpu().numpy() if collect_residuals else None


def bilateral(p):
    return np.concatenate([p, p], axis=1)


def initial_candidates():
    mixes = np.array([0., 1., .5, .5, .25, .75, .25, .75])[:, None, None]
    trial = old[:6] * (1 - mixes) + old[6:] * mixes
    for i in range(POP):
        trial[i, :, 3] = np.floor(trial[i, :, 3]) if i in [2, 4, 5] else np.ceil(trial[i, :, 3])
    return trial


def probes(center, scale):
    trial = np.tile(center, (POP, 1, 1))
    delta = np.array([.015, .32, .18, 1.]) * scale
    for axis in range(3):
        width = np.full(6, delta[axis])
        if axis == 0:
            width[5] *= .08
        direction = np.where(center[:, axis] + width <= bounds_high[:, axis], 1., -1.)
        trial[axis + 1, :, axis] += width * direction
        trial[axis + 5, :, axis] -= width * direction
    trial[4, :, 3] += np.where(center[:, 3] < 6, 1., -1.)
    return np.clip(trial, bounds_low, bounds_high)


def gauss_newton_trials(clips, trial, residuals):
    """Use fitting-residual Jacobians for bounded continuous proposals at neighboring integer delays."""
    center = trial[0]
    proposals = trial.copy()
    w = joint_weights(clips, 'fit')
    joints = np.array([int(e['joint'][1:])-1 for e, _ in clips])
    for j in range(6):
        idx = joints == j
        weighted = residuals[idx] * np.sqrt(.5*w[idx, None, None])
        zero = weighted[:, 0, :].ravel()
        cols = []
        for k in range(4):
            plus, minus = ((k+1, k+5) if k < 3 else (4, 0))
            span = trial[plus, j, k] - trial[minus, j, k]
            cols.append((weighted[:, plus, :] - weighted[:, minus, :]).ravel() / span)
        jac = np.stack(cols, axis=1)
        low, high = bounds_low[j, :3] - center[j, :3], bounds_high[j, :3] - center[j, :3]
        # This 4-column reduction preserves the full least-squares objective.
        q, r = np.linalg.qr(jac, mode='reduced')
        projected = q.T @ zero
        for k in range(1, POP):
            shift = [0, -1, 1, 0, -1, 1, 0][k-1]
            delay = int(np.clip(center[j, 3] + shift, 0, 6))
            alpha = [1., 1., 1., .5, .5, .5, .25][k-1]
            step = lsq_linear(r[:, :3], -projected - r[:, 3]*(delay-center[j, 3]), bounds=(low, high)).x
            proposals[k, j, :3] = np.clip(center[j, :3] + alpha*step, bounds_low[j, :3], bounds_high[j, :3])
            proposals[k, j, 3] = delay
    return proposals


def choose(trials, sides):
    pooled = (sides[:6] + sides[6:]) * .5
    chosen = pooled.argmin(1)
    return trials[chosen, np.arange(6)]


def main():
    clips = load_clips('fit')
    raw = {e['raw_sha256'] for e, _ in clips}
    state_path = out / 'fit_state.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {'sources': source_hashes, 'next': 0}
    assert state['sources'] == source_hashes
    if (out / 'pace_selection.json').is_file():
        raise FileExistsError('Completed package already present')
    initial = state['next']
    if initial:
        center = np.asarray(state['center'])
    env = create_env(len(clips))
    try:
        for stage in range(initial, 5):
            if stage == 0:
                trials = initial_candidates()
            elif stage in [1, 3]:
                trials = probes(center, 1. if stage == 1 else .45)
            else:
                trials = np.asarray(state['proposals'])
            scores, _, residuals = replay(env, clips, bilateral(trials), f'fit_{stage+1}_of_5', 'fit',
                                          collect_residuals=stage in [1, 3])
            center = choose(trials, scores)
            if residuals is not None:
                proposed = gauss_newton_trials(clips, trials, residuals)
                proposed[0] = center
                state['proposals'] = proposed.tolist()
                del residuals
            state.update(next=stage+1, center=center.tolist())
            write(out / f'fit_pass_{stage+1}.json', dict(trials=trials.tolist(), side_mse=scores.tolist(),
                                                        selected=center.tolist()))
            write(state_path, state)
            print(f'Completed fitting replay {stage+1}/5', flush=True)

        candidate = np.repeat(bilateral(center[None]), POP, axis=0)
        candidate[1] = old
        scores, _, _ = replay(env, clips, candidate, 'all_pairs_combined_fit', 'fit')
        params = {k: prior[k] for k in ['model_type','dt','delay_mode','encoder_zero_bias','official_actuator_sha256',
                                        'fixed_pd','effort_velocity_limits','torque_speed_envelope','torque_speed_envelope_sha256']}
        params.update(previous_parameters_sha256=digest(PREVIOUS), refitted_joints=NAMES,
                      source_manifests=source_hashes, holdout_used_for_parameter_selection=False, joints={})
        paired = {}
        for j in range(6):
            model = dict(zip(FIELDS, map(float, center[j])))
            model['command_delay_steps'] = int(model['command_delay_steps'])
            model.update(command_delay_seconds=.005*model['command_delay_steps'], encoder_bias=0.)
            counts, by_side = {}, {}
            for side in 'LR':
                name = side + str(j+1)
                params['joints'][name] = model
                counts[side] = sum(e['joint'] == name for e, _ in clips)
                by_side[side] = float(np.rad2deg(np.sqrt(scores[NAMES.index(name), 0])))
            paired[str(j+1)] = dict(values=model, fit_records_per_side=counts, side_weights={'L': .5, 'R': .5},
                                    fit_rmse_deg_per_side=by_side)
        write(out / 'frozen_fit.json', params)
        frozen = digest(out / 'frozen_fit.json')
        write(out / 'fit_records.json', [dict(joint=e['joint'], origin=e['origin'], name=e.get('name',e['file']),
                                              raw_sha256=e['raw_sha256'], file=e['file'], sha256=e['sha256'],
                                              group=e['group'], manifest_used=e['manifest_used'],
                                              within_side_weight=float(w))
                                         for (e, _), w in zip(clips, joint_weights(clips, 'fit'))])
        val = load_clips('validation')
        assert not raw.intersection(e['raw_sha256'] for e, _ in val)
        assert sum(e['origin']=='supplement' for e, _ in val) == 2
        assert all(e['group']==7 or (e['origin']=='supplement' and e['wave']['f0']==2.3) for e, _ in val)
        vs, per, _ = replay(env, val, candidate, 'independent_validation', 'validation')
        final_deg, old_deg = [np.rad2deg(np.sqrt(vs[:, i])).tolist() for i in (0, 1)]
        records = [dict(entry=e, previous_rmse_rad=float(np.sqrt(per[i, 1])), refitted_rmse_rad=float(np.sqrt(per[i, 0])))
                   for i, (e, _) in enumerate(val)]
        # Historical V8 R1 acceptance separated its two additional 2.3-Hz holdouts.
        qualified = (all(v < (5. if name=='R1' else 3.) for name,v in zip(NAMES, final_deg))
                     and all(np.rad2deg(item['refitted_rmse_rad'])<3. for item in records if item['entry']['origin']=='supplement'))
        valid = dict(parameters_sha256=frozen, baseline_parameters_sha256=digest(PREVIOUS), replay_complete=True,
                     joint_order=NAMES, holdout_used_for_parameter_selection=False, records=records,
                     previous_rmse_deg=old_deg, final_rmse_deg=final_deg, fixed_base=True, recorded_initial_orientation=True,
                     simulation_dt=.005, source_manifests=source_hashes, group7_records=46, independent_r1_extra=2)
        write(out / 'pace_parameters.json', params)
        assert digest(out / 'pace_parameters.json') == frozen
        write(out / 'pace_replay_validation.json', valid)
        write(out / 'pace_selection.json', dict(accepted_for_training=bool(qualified),
              parameters_sha256=frozen, validation_sha256=digest(out/'pace_replay_validation.json'),
              holdout_used_for_parameter_selection=False, parameters_selected_before_final_holdout=True,
              training_scope='v14_paired_pace_scratch', paired_training=paired,
              admission='V8 offline bounds: per-joint RMSE <3 degrees, pooled R1 <5, individual supplementary R1 <3.',
              limitations=['Recorded hardware excludes any later L4 replacement.','Fixture validation only; cross-robot walking remains untested.','Some recordings have residual base motion.']))
        write(out / 'progress.json', dict(stage='complete', accepted_for_training=bool(qualified)))
    finally:
        env.close()


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        write(out/'failure.json', {'traceback': traceback.format_exc(), 'time': time.time()})
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
