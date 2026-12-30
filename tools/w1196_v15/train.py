"""Train the V15 standing specialist locally; the walking expert is immutable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--num_envs', type=int, default=2048)
parser.add_argument('--max_iterations', type=int, default=200001)
parser.add_argument('--source', type=Path, default=ROOT/'logs/rsl_rl/w1196_v8_flat_stand_pose/2026-11-20_from75000_4096_seed42/model_76600.pt')
parser.add_argument('--fit', type=Path, default=ROOT/'reports/w1196_v14_paired_fit_20261126')
parser.add_argument('--bank', type=Path, default=ROOT/'reports/w1196_v15_handoff_20261127/bank.npz')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(ROOT/'tools'))
from w1196_v8.validation import verify_inputs

fit_files = [args.fit/name for name in ('pace_parameters.json', 'pace_replay_validation.json', 'pace_selection.json')]
admission = verify_inputs(*fit_files, paired=True)
source_sha = hashlib.sha256(args.source.read_bytes()).hexdigest()
if source_sha != '32be3fe803e03b3fcc122df5eaeafd57870c345afd84c61d5fd9fa7a71027588':
    raise ValueError('Expected the original approved flat stand-pose 76600 actor')
app = AppLauncher(args).app

import gymnasium as gym
import torch
import yaml
from isaaclab.utils.io import dump_yaml
from rsl_rl.runners import OnPolicyRunner
from pace_sim2real.utils import PaceDCMotor
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v15.configuration import W1196V15EnvCfg, W1196V15RunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.body_env_cfg import delay_randomization_contract, zero_bias_contract
from unitree_rl_lab.tasks.locomotion.robots.w1196_v8.body_env_cfg import apply_pace
from unitree_rl_lab.tasks.locomotion.robots.w1196_v14.exploration import bound_exploration


def save(filename, info):
    (args.output/filename).write_text(json.dumps(info, indent=2) + '\n')


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = W1196V15EnvCfg()
    agent = W1196V15RunnerCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = args.device
    cfg.handoff_bank = str(args.bank.resolve())
    agent.max_iterations = args.max_iterations
    physics = apply_pace(cfg, fit_files[0])
    env = gym.make('Unitree-W1196-Standing-V15-PACE-DC', cfg=cfg).unwrapped
    try:
        wrapped = CheckedRslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=str(args.output), device=env.device)
        policy = runner.alg.policy
        checkpoint = torch.load(args.source, map_location='cpu', weights_only=False)
        actor = {key.removeprefix('actor.'): tensor for key, tensor in checkpoint['model_state_dict'].items() if key.startswith('actor.')}
        policy.actor.load_state_dict(actor, strict=True)
        assert not agent.policy.actor_obs_normalization and not runner.alg.optimizer.state
        bounds = (.025, .15)
        bound_exploration(runner.alg, bounds)
        torch.testing.assert_close(policy.std, torch.full_like(policy.std, .04))
        art = env.scene['robot']
        assert all(type(a) is PaceDCMotor and not a.is_implicit_model for a in art.actuators.values())
        assert len(art.actuators) == 12 and cfg.commands.base_velocity.rel_standing_envs == 1.
        assert int(env.handoffs) > 0 and int(env.reset_count) == args.num_envs
        obs = wrapped.get_observations()['policy']
        assert obs.shape == (args.num_envs, 705) and obs[:, 90:135].count_nonzero() == 0 and obs[:, -30:].count_nonzero() == 0
        for name in ('gait','feet_clearance','track_lin_vel_xy'):
            assert name not in env.reward_manager.active_terms
        recovery_terms = ('recovery_landing', 'recovered_stance_width')
        for name in recovery_terms:
            assert name in env.reward_manager.active_terms, f'Missing standing recovery reward {name}'
        assert (env._v15_disturbance_release_tick == -1).all(), 'Reset must clear real disturbance history'
        torch.testing.assert_close(cfg.rewards.quiet_pose.func(env)[env.episode_length_buf == 0].min(), torch.tensor(0.,device=env.device))
        for path in fit_files:
            shutil.copy2(path, args.output/path.name)
        save('parameter_validation_chain.json', admission)
        dump_yaml(str(args.output/'params/env.yaml'), cfg)
        dump_yaml(str(args.output/'params/agent.yaml'), agent)
        export_deploy_cfg(env, str(args.output), policy_action_clip=agent.clip_actions)
        path = args.output/'params/deploy.yaml'
        export = yaml.safe_load(path.read_text())
        for name, group in export['actuators'].items():
            act = art.actuators[name]
            group['torque_model'] = 'dc_motor'
            group['saturation_effort'] = float(act._saturation_effort)
            delay = physics['joints'][name]['command_delay_steps']
            group['delay'] = [delay + delta for delta in cfg.pace_extra_delay_steps]
        for key, attribute in [('armature','default_joint_armature'),('friction','default_joint_friction_coeff'),
                               ('dynamic_friction','default_joint_dynamic_friction_coeff'),('viscous_friction','default_joint_viscous_friction_coeff')]:
            vector = getattr(art.data, attribute)[0].tolist()
            export[key] = [vector[art.joint_names.index(joint)] for joint in export['joint_names']]
        export.update(pace_parameters_sha256=cfg.pace_parameters_sha256, pace_model='official_pace_dc_v0.2.0',
                      command_delay_steps={n:physics['joints'][n.removeprefix('joint_')]['command_delay_steps'] for n in export['joint_names']},
                      command_delay_randomization=delay_randomization_contract(cfg), encoder_zero_bias_randomization=zero_bias_contract(),
                      encoder_zero_bias=False, sim2sim_delay_default='fitted_nominal_without_extra', sim2sim_zero_bias_default='zero',
                      torque_speed_envelope=physics['torque_speed_envelope'], delay_mode='command')
        path.write_text(yaml.safe_dump(export, sort_keys=False))
        reward_dir = ROOT / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v15'
        reward_paths = [reward_dir / name for name in ('configuration.py', 'recovery_step.py', 'recovery_stance.py')]
        save('provenance.json', dict(experiment_version='v15', reward_revision='recovery_landing_and_stance_width',
             recovery_reward_weights={name: env.reward_manager.get_term_cfg(name).weight for name in recovery_terms},
             reward_source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in reward_paths},
             task='Unitree-W1196-Standing-V15-PACE-DC',
             initialization='V8 76600 actor only; new critic, optimizer, std and iteration count', source=str(args.source),
             source_sha256=source_sha, pace_sha256=cfg.pace_parameters_sha256, handoff_bank=str(args.bank),
             handoff_bank_sha256=hashlib.sha256(args.bank.read_bytes()).hexdigest(), handoff_fraction=cfg.handoff_fraction,
             quiet_cohort_fraction=.2, num_envs=env.num_envs, initial_handoffs=int(env.handoffs), seed=cfg.seed,
             save_interval=agent.save_interval, last_planned_iteration=agent.max_iterations-1,
             initial_std=.04, std_bounds=bounds, actor_input_dimension=obs.shape[1], actor_action_dimension=12,
             real_robot_experiment=False))
        print(f'[V15 VERIFIED] {env.num_envs} envs, {int(env.handoffs)} walking handoff states at reset, actor=76600, zero command and gated phase', flush=True)
        save('runtime.json', dict(pid=os.getpid(), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
             start_ticks=Path('/proc/self/stat').read_text().rsplit(') ', 1)[1].split()[19]))
        runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)
    finally:
        env.close()


try:
    main()
finally:
    app.close()
