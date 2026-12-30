"""Offline PACE fitting: six independent recordings per joint, seventh held out.

Replicate each candidate over all six recordings in parallel; reset each replica
to its own measured initial state and fixed IMU orientation. Original implicit PD,
limits, encoder zero and 1:1 mapping remain unchanged. No ROS/hardware imports.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from protocol import ROOT, NAMES, DT, contract
from fit_batch_data import load_recordings, pack_recordings, equal_recording_mse


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main():
    from isaaclab.app import AppLauncher
    import torch
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--joint', choices=NAMES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--population', type=int, default=32)
    parser.add_argument('--iterations', type=int, default=40)
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--profile-parameters', type=Path,
        help='Offline one-parameter sensitivity around a frozen joint fit; no optimization or holdout access')
    AppLauncher.add_app_launcher_args(parser)
    a = parser.parse_args()
    if a.population < 4 or a.iterations < 1:
        parser.error('Population >= 4 and iterations >= 1 required')
    if a.output.exists():
        raise FileExistsError(a.output)
    c = contract(); j = NAMES.index(a.joint); population = a.population
    if a.profile_parameters:
        # A deployed policy can now be V4. Reproduce the archived identification
        # contract without changing common.yaml or trusting unverified old files.
        frozen=json.loads(a.manifest.read_text())['contract']
        for relative,expected in frozen['hashes'].items():
            path=(ROOT/relative).resolve()
            if not path.is_relative_to(ROOT.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError('Archived source/model hash mismatch: '+relative)
        for key in ('stiffness','damping','effort','joint_names','dt','default_joint_pos',
                    'joint_command_space','encoder_bias','hardware','topics'):
            if c[key]!=frozen[key]: raise ValueError('Hardware contract changed: '+key)
        c=frozen
    records = load_recordings(a.manifest, a.joint, 'fit', c)
    num_clips = len(records); num_envs = population * num_clips
    baseline = torch.tensor([*c['armature'], *c['viscous_friction'], *c['friction'], *[0.]*12, 0.])
    bounds = torch.stack((baseline, baseline), dim=1)
    bounds[j] = torch.tensor([1e-5, .02 if a.joint.endswith('6') else .2])
    bounds[12+j] = torch.tensor([0., 1.5]); bounds[24+j] = torch.tensor([0., 1.])
    bounds[48] = torch.tensor([0., 6.])
    a.output.mkdir(parents=True)
    metadata = dict(joint=a.joint, contract=c, bounds=bounds.tolist(),
                    population=population, iterations=a.iterations, num_envs=num_envs,
                    manifest=str(a.manifest.resolve()),
                    manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                    fitting_recordings=[e for e, _ in records],
                    objective='equal mean of six per-recording active-joint position MSEs',
                    independent_initial_states=True, recorded_base_orientation_per_clip=True,
                    encoder_bias_fixed_zero=True, original_implicit_pd=True,
                    training_or_hardware_modified=False, diagnostic_only=bool(a.self_check or a.profile_parameters))
    save(a.output/'contract.json', metadata)
    app = AppLauncher(a).app
    env = None
    try:
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.assets import ArticulationCfg
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdPhysics
        from pace_sim2real import PaceCfg, PaceSim2realEnvCfg, PaceSim2realSceneCfg, CMAESOptimizer
        import cmaes
        spec = importlib.util.spec_from_file_location('w1196_batch_identification_asset',
            ROOT/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/w1196_cfg.py')
        module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
        robot = module.W1196_CFG.copy(); robot.prim_path = '{ENV_REGEX_NS}/Robot'
        robot.articulation_root_prim_path = '/base'

        @sim_utils.clone
        def spawn_fixed_robot(prim_path, spawn_cfg, translation=None, orientation=None):
            prim = sim_utils.spawn_from_usd(prim_path, spawn_cfg, translation=translation, orientation=orientation)
            stage = prim.GetStage(); base_path = prim.GetPath().AppendPath('base/base')
            base = stage.GetPrimAtPath(base_path)
            if not base.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError('W1196 rigid base path changed')
            for item in Usd.PrimRange(prim):
                if item != base and item.HasAPI(UsdPhysics.ArticulationRootAPI):
                    item.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            UsdPhysics.ArticulationRootAPI.Apply(base)
            sim_utils.modify_articulation_root_properties(str(base_path),
                spawn_cfg.articulation_props.replace(fix_root_link=True), stage)
            return prim

        robot.spawn.func = spawn_fixed_robot
        robot.init_state = ArticulationCfg.InitialStateCfg(pos=(0., 0., 1.2),
            joint_pos={'joint_'+n:float(v) for n, v in zip(NAMES, c['default_joint_pos'])}, joint_vel={'.*':0.})
        scene = PaceSim2realSceneCfg(robot=robot, num_envs=num_envs, env_spacing=2.5)
        scene.sky_light.spawn = sim_utils.DomeLightCfg(intensity=500.)
        pace = PaceCfg(robot_name='w1196', data_dir='', joint_order=['joint_'+n for n in NAMES], bounds_params=bounds)
        cfg = PaceSim2realEnvCfg(scene=scene, sim2real=pace)
        cfg.scene.robot.spawn.articulation_props.fix_root_link = None
        cfg.seed = 0; cfg.sim.dt = DT; cfg.decimation = 1; cfg.sim.device = a.device
        cfg.sim.render_interval = 100000
        env = ManagerBasedRLEnv(cfg=cfg); art = env.scene['robot']; device = env.device
        ids = torch.tensor([art.joint_names.index('joint_'+n) for n in NAMES], device=device)
        rows = torch.arange(num_envs, device=device)
        clip_ids = torch.arange(num_clips, device=device).repeat_interleave(population)
        if not art.is_fixed_base or any(type(x).__name__ != 'ImplicitActuator' for x in art.actuators.values()):
            raise ValueError('Expected fixed base and original ImplicitActuator')
        for key, actual in [('stiffness', art.data.default_joint_stiffness), ('damping', art.data.default_joint_damping),
                            ('armature', art.data.default_joint_armature)]:
            torch.testing.assert_close(actual[0, ids], torch.tensor(c[key], device=device), atol=1e-6, rtol=1e-5)

        def verify_root(pose):
            actual = art.root_physx_view.get_root_transforms()
            # PhysX uses xyzw; input pose uses wxyz. Quaternion sign is immaterial.
            quat = actual[:, [6, 3, 4, 5]]
            error = torch.minimum(torch.linalg.vector_norm(quat-pose[:, 3:], dim=1),
                                  torch.linalg.vector_norm(quat+pose[:, 3:], dim=1))
            position_error = (actual[:, :3]-pose[:, :3]).abs().max()
            if float(error.max()) > 2e-4 or float(position_error) > 2e-4:
                raise ValueError(f'Fixed base pose mismatch: quat={float(error.max())}, pos={float(position_error)}')

        @torch.inference_mode()
        def replay(params, packed):
            if params.shape != (population, 49) or not torch.isfinite(params).all():
                raise ValueError('Invalid candidate parameters')
            expanded = params.repeat(num_clips, 1)
            delay = expanded[:, 48].long()
            if torch.any(delay < 0) or torch.any(delay > 6) or torch.count_nonzero(expanded[:, 36:48]):
                raise ValueError('Only 0..6 command-delay steps and zero encoder bias supported')
            env.reset()
            root_pose = torch.cat((env.scene.env_origins + torch.tensor([0., 0., 1.2], device=device),
                                   packed['quaternion'][clip_ids]), dim=1)
            art.write_root_pose_to_sim(root_pose, env_ids=rows)
            art.write_joint_armature_to_sim(expanded[:, :12], joint_ids=ids, env_ids=rows)
            art.write_joint_viscous_friction_coefficient_to_sim(expanded[:, 12:24], joint_ids=ids, env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(0., joint_ids=ids, env_ids=rows)
            art.write_joint_friction_coefficient_to_sim(expanded[:, 24:36], joint_ids=ids, env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(expanded[:, 24:36], joint_ids=ids, env_ids=rows)
            torch.testing.assert_close(art.root_physx_view.get_dof_armatures().to(device)[:, ids], expanded[:, :12])
            initial = packed['initial'][clip_ids]
            art.write_joint_state_to_sim(initial, packed['velocity'][clip_ids], joint_ids=ids, env_ids=rows)
            art.set_joint_position_target(initial, joint_ids=ids)
            art.set_joint_velocity_target(torch.zeros_like(initial), joint_ids=ids)
            art.set_joint_effort_target(torch.zeros_like(initial), joint_ids=ids)
            env.scene.write_data_to_sim()
            verify_root(root_pose)
            target = packed['target']; steps = target.shape[1]
            lengths = torch.tensor(packed['lengths'], device=device)[clip_ids]
            trajectory = torch.empty((num_envs, steps, 12), device=device)
            actions = torch.zeros((num_envs, 12), device=device)
            for k in range(steps):
                trajectory[:, k] = art.data.joint_pos[:, ids]
                indices = torch.minimum((k-delay).clamp(min=0), lengths-1)
                actions[:, ids] = target[clip_ids, indices]
                _, _, terminated, truncated, _ = env.step(actions)
                if k == 1:
                    verify_root(root_pose)
                # No recording is long enough to time out. Reject any unexpected reset.
                if k % 500 == 0 and (bool(terminated.any()) or bool(truncated.any())):
                    raise ValueError('Unexpected episode reset during replay')
            verify_root(root_pose)
            if not torch.isfinite(trajectory).all():
                raise ValueError('Nonfinite simulation trajectory')
            return trajectory.reshape(num_clips, population, steps, 12)

        packed = pack_recordings(records, device, 300 if a.self_check else None)
        params = baseline.to(device).repeat(population, 1)
        if a.profile_parameters:
            selected=json.loads(a.profile_parameters.read_text())
            if selected['active_joint'] != a.joint or selected['contract_hashes'] != c['hashes']:
                raise ValueError('Frozen fit identity/contract mismatch')
            center=torch.tensor(selected['parameters'],dtype=torch.float32)
            candidates=[('original',baseline.clone()),('selected',center.clone())]
            grids={
                'armature':(j, [.0001,.001,.005,.01,.02,.04] if a.joint.endswith('6') else [.00001,.025,.05,.1,.2,.4,.8]),
                'viscous_friction':(12+j,[0.,.5,1.,1.5,2.,3.,6.]),
                'coulomb_friction':(24+j,[0.,.25,.5,1.,1.5,2.,3.]),
                'command_delay_steps':(48,list(range(7))),
            }
            for field,(index,values) in grids.items():
                for value in values:
                    candidate=center.clone();candidate[index]=value
                    candidates.append((f'{field}={value}',candidate))
            if len(candidates)>population:
                raise ValueError(f'Profile needs population >= {len(candidates)}')
            params=center.to(device).repeat(population,1)
            params[:len(candidates)]=torch.stack([v for _,v in candidates]).to(device)
            q=replay(params,packed)
            scores,per_clip=equal_recording_mse(q,packed['measured'],packed['lengths'],j)
            records_out=[]
            for index,(label,values) in enumerate(candidates):
                records_out.append(dict(label=label,rmse_rad=float(scores[index].sqrt()),
                    per_clip_rmse_rad=per_clip[:,index].sqrt().cpu().tolist(),
                    active_parameters=[float(values[k]) for k in [j,12+j,24+j,48]]))
            save(a.output/'profile.json',dict(joint=a.joint,diagnostic_only=True,
                method='one parameter at a time around frozen selected fit; six fitting clips only',
                holdout_accessed=False,source=str(a.profile_parameters.resolve()),
                source_sha256=hashlib.sha256(a.profile_parameters.read_bytes()).hexdigest(),
                parameter_order=['armature','viscous_friction','coulomb_friction','command_delay_steps'],
                candidates=records_out,training_or_hardware_modified=False))
            print('[sensitivity profile] complete',a.output,flush=True)
            return
        if a.self_check:
            # An independent repeated rollout must recover a known synthetic row
            # and distinguish it from nominal dynamics, for all six clips.
            params[1, j] = .008 if a.joint.endswith('6') else .12
            params[1, 12+j] = .65; params[1, 24+j] = .2; params[1, 48] = 3
            first = replay(params, packed); second = replay(params, packed)
            score, per_clip = equal_recording_mse(second, first[:, 1], packed['lengths'], j)
            if float(score[1].sqrt()) > 2e-5 or float(score[0]) <= float(score[1]) + 1e-9:
                raise ValueError('Synthetic replay failed repeatability or candidate discrimination')
            save(a.output/'result.json', dict(self_check=True, diagnostic_only=True, six_independent_clips=True,
                fixed_base_pose_verified=True, armature_readback_verified=True,
                truth_replay_rmse_rad=float(score[1].sqrt()), nominal_vs_truth_rmse_rad=float(score[0].sqrt()),
                per_clip_truth_rmse_rad=per_clip[:, 1].sqrt().cpu().tolist(), training_or_hardware_modified=False))
            print('[batch self-check] PASS', flush=True)
            return

        start = time.monotonic()
        baseline_q = replay(params, packed)[:, 0].clone()
        baseline_scores, baseline_per = equal_recording_mse(baseline_q[:, None], packed['measured'], packed['lengths'], j)
        best_score = float(baseline_scores[0]); best = baseline.clone(); best_q = baseline_q.clone()
        history = []
        save(a.output/'progress.json', dict(status='baseline_complete', joint=a.joint, iteration=0,
             iterations=a.iterations, baseline_rmse_rad=best_score**.5, elapsed_seconds=time.monotonic()-start))
        print(f'[PACE multi {a.joint}] six-clip baseline RMSE={best_score**.5:.7f}', flush=True)

        class ReducedPACE(CMAESOptimizer):
            active = None
            def __init__(self):
                # PACE config stores all fitting data. Boundaries are in contract.json;
                # the actual replay above is independent per recording, never concatenated.
                combined = {key:torch.cat([d[key] for _, d in records])
                            for key in ('time', 'dof_pos', 'des_dof_pos')}
                super().__init__(bounds.to(device), population, str(a.output/'optimization'), NAMES,
                                 a.iterations, combined, device, epsilon=None, save_interval=0)
                self.active = torch.nonzero(bounds[:, 0] != bounds[:, 1]).flatten().to(device)
                self.optimizer = cmaes.CMA(mean=np.zeros(len(self.active)), sigma=.5,
                    bounds=np.tile([-1., 1.], (len(self.active), 1)), seed=0, population_size=population)
                self.params = torch.zeros(population, len(self.active), device=device)
                self._reset_population()

            def _params_to_sim_params(self, params):
                if self.active is not None:
                    full = torch.zeros((*params.shape[:-1], 49), device=params.device, dtype=params.dtype)
                    full[..., self.active] = params; params = full
                return super()._params_to_sim_params(params)

        def selected_payload():
            return dict(active_joint=a.joint, joint_names=NAMES, parameters=best.tolist(),
                        delay_steps=int(best[48]), delay_seconds=int(best[48])*DT, dt=DT,
                        fitting_recordings=[e for e, _ in records], contract_hashes=c['hashes'],
                        selected_by='lowest tested equal-recording mean MSE, including original baseline',
                        encoder_bias_fixed_zero=True, training_or_hardware_modified=False)

        opt = ReducedPACE()
        try:
            for iteration in range(a.iterations):
                tick = time.monotonic()
                q = replay(opt.sim_params, packed)
                scores, per_clip = equal_recording_mse(q, packed['measured'], packed['lengths'], j)
                index = int(scores.argmin()); score = float(scores[index])
                if score < best_score:
                    best_score = score; best = opt.sim_params[index].cpu().clone(); best_q = q[:, index].clone()
                history.append(dict(iteration=iteration+1, best_rmse_rad=best_score**.5,
                    population_min_rmse_rad=score**.5, per_clip_population_best_rmse_rad=per_clip[:, index].sqrt().cpu().tolist(),
                    seconds=time.monotonic()-tick))
                opt.scores = scores; opt.scores_counter = 1; opt.evolve()
                save(a.output/'selected_parameters.json', selected_payload())
                save(a.output/'history.json', history)
                save(a.output/'progress.json', dict(status='fitting', joint=a.joint, iteration=iteration+1,
                    iterations=a.iterations, baseline_rmse_rad=float(baseline_scores[0].sqrt()),
                    best_rmse_rad=best_score**.5, last_iteration_seconds=history[-1]['seconds'],
                    elapsed_seconds=time.monotonic()-start))
                print(f'[PACE multi {a.joint}] {iteration+1}/{a.iterations} RMSE={best_score**.5:.7f} rad', flush=True)
        finally:
            opt.close()
        # Freeze the selected result before opening the held-out tensor.
        save(a.output/'selected_parameters.json', selected_payload())
        selected_hash = hashlib.sha256((a.output/'selected_parameters.json').read_bytes()).hexdigest()
        validation = load_recordings(a.manifest, a.joint, 'validation', c)
        validation_packed = pack_recordings(validation * num_clips, device)
        compare_params = baseline.to(device).repeat(population, 1)
        compare_params[1] = best.to(device)
        validation_q = replay(compare_params, validation_packed)[0, :2]
        if hashlib.sha256((a.output/'selected_parameters.json').read_bytes()).hexdigest() != selected_hash:
            raise ValueError('Frozen parameters changed during validation')
        _, fitted_per = equal_recording_mse(best_q[:, None], packed['measured'], packed['lengths'], j)
        reports = []
        from plot import plot_comparison
        for i, (entry, data) in enumerate(records + validation):
            n = len(data['time'])
            if i < num_clips:
                target = packed['target'][i, :n]; bq = baseline_q[i, :n]; fq = best_q[i, :n]
            else:
                target = validation_packed['target'][0, :n]; bq, fq = validation_q
            measured = data['dof_pos'].to(device)
            rmse = ((fq-measured).square().mean(dim=0)).sqrt().cpu().tolist()
            if data.get('support_pose_override'):
                rmse[NAMES.index(data['support_pose_override']['joint'])] = None
            role = 'fit' if i < num_clips else 'validation'
            item = dict(group=entry['group'], role=role, baseline_rmse_rad=float((bq[:, j]-measured[:, j]).square().mean().sqrt()),
                        fitted_rmse_rad=float((fq[:, j]-measured[:, j]).square().mean().sqrt()),
                        all_joint_rmse_rad=rmse, quality=data['quality'], support_pose_override=data.get('support_pose_override'))
            reports.append(item)
            prefix = a.output/f"{role}_{entry['group']:02d}"
            np.savez_compressed(prefix.with_suffix('.npz'), time=data['time'].numpy(),
                target=target.cpu().numpy(), real=measured.cpu().numpy(), baseline=bq.cpu().numpy(), fitted=fq.cpu().numpy())
            plot_comparison(prefix.with_suffix('.npz'), prefix.with_suffix('.png'), a.joint)
        result = dict(active_joint=a.joint, baseline_fit_rmse_rad=float(baseline_scores[0].sqrt()),
            fitted_fit_rmse_rad=best_score**.5, records=reports, validation_is_held_out=True,
            frozen_parameters_sha256=selected_hash, iterations=a.iterations, population=population,
            elapsed_seconds=time.monotonic()-start, original_implicit_pd=True, encoder_bias_fixed_zero=True,
            fixed_base=True, training_or_hardware_modified=False,
            limitations='Fixed-base model excludes waist motion and support forces. Delay is effective host command/feedback-chain lag. Other joints remain nominal during each joint fit; combined parameters require subsequent validation.')
        save(a.output/'result.json', result)
        save(a.output/'progress.json', dict(status='complete', joint=a.joint, iteration=a.iterations,
             iterations=a.iterations, elapsed_seconds=time.monotonic()-start))
        print('[PACE multi] COMPLETE ' + a.joint, flush=True)
    except Exception:
        import traceback
        save(a.output/'failure.json', dict(error=traceback.format_exc()))
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()
