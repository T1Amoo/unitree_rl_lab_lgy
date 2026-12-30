"""V4 from scratch with exactly V2 objectives and PACE-identified implicit dynamics."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parameters',type=Path,required=True)
p.add_argument('--validation',type=Path)
p.add_argument('--num_envs',type=int,default=4096)
p.add_argument('--max_iterations',type=int,default=50000)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--diagnostic',action='store_true')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
if not a.diagnostic:
    if a.validation is None:raise ValueError('Combined-model replay validation required')
    validation=json.loads(a.validation.read_text())
    assert validation['passed'] and validation['parameters_sha256']==hashlib.sha256(a.parameters.read_bytes()).hexdigest()
    assert not validation['diagnostic_only'] and len(validation['joints'])==12
app=AppLauncher(a).app
import gymnasium as gym
import torch
import yaml
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v4.body_env_cfg import W1196V4EnvCfg,apply_pace,verify_v2_equivalence
from unitree_rl_lab.tasks.locomotion.robots.w1196_v4.agents import W1196V4PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v4.actuator import PaceImplicitActuator
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.agents import W1196V2PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True


def save(name,data):
    (a.output/name).write_text(json.dumps(data,indent=2)+'\n')


def main():
    a.output.mkdir(parents=True,exist_ok=False)
    cfg=W1196V4EnvCfg();agent=W1196V4PPORunnerCfg();reference=W1196V2PPORunnerCfg()
    params=apply_pace(cfg,a.parameters,diagnostic=a.diagnostic)
    assert verify_v2_equivalence(cfg)
    for field in ('policy','algorithm'):assert getattr(agent,field).to_dict()==getattr(reference,field).to_dict()
    for field in ('num_steps_per_env','clip_actions','obs_groups','save_interval'):assert getattr(agent,field)==getattr(reference,field)
    cfg.scene.num_envs=a.num_envs;cfg.seed=agent.seed=42;cfg.sim.device=agent.device=a.device
    agent.max_iterations=a.max_iterations
    env=gym.make('Unitree-W1196-Velocity-V4-PACE',cfg=cfg).unwrapped
    try:
        art=env.scene['robot'];names=art.joint_names
        for field,attribute in [('armature','default_joint_armature'),('viscous_friction','default_joint_viscous_friction_coeff'),
                                ('static_dynamic_friction','default_joint_friction_coeff')]:
            expected=torch.tensor([params['joints'][n.removeprefix('joint_')][field] for n in names],device=env.device)
            torch.testing.assert_close(getattr(art.data,attribute)[0],expected,atol=1e-7,rtol=1e-5)
        assert all(isinstance(act,PaceImplicitActuator) and act.is_implicit_model for act in art.actuators.values())
        # Verify the actual PhysX drive targets at physics cadence, including different joint lags.
        env.reset();history=[]
        torch.testing.assert_close(art._joint_pos_target_sim,art.data.joint_pos,rtol=0,atol=1e-7)
        # Start a known test waveform; prehistory is its first target, just as in PACE.
        for actuator in art.actuators.values():actuator.command_delay.reset()
        for step in range(16):
            target=art.data.default_joint_pos+torch.tensor([.002*step*(i+1)/12 for i in range(12)],device=env.device)
            history.append(target.clone());art.set_joint_position_target(target)
            env.scene.write_data_to_sim()
            expected=torch.stack([history[max(0,step-params['joints'][n.removeprefix('joint_')]['command_delay_steps'])][:,i]
                                  for i,n in enumerate(names)],dim=1)
            torch.testing.assert_close(art._joint_pos_target_sim,expected,rtol=0,atol=1e-7)
            env.sim.step(render=False);env.scene.update(env.physics_dt)
        env.reset()
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        obs=wrapped.get_observations()
        assert obs['policy'].shape==(a.num_envs,705) and obs['critic'].shape==(a.num_envs,3735)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=str(a.output),device=a.device)
        assert not runner.alg.optimizer.state_dict()['state'] and runner.current_learning_iteration==0
        assert torch.allclose(runner.alg.policy.std,torch.ones_like(runner.alg.policy.std))
        provenance=dict(task='Unitree-W1196-Velocity-V4-PACE',initialization='random',loaded_checkpoint=None,
            optimizer_state_entries_at_start=0,initial_iteration=0,seed=42,num_envs=a.num_envs,
            target_iterations=a.max_iterations,parameters_sha256=cfg.pace_parameters_sha256,
            v2_rewards_commands_events_observations_actions_curriculum_unchanged=True,
            v2_ppo_unchanged=True,encoder_zero_bias=False,pd_and_effort_velocity_limits_unchanged=True,
            changed=['armature','viscous_friction','static_dynamic_friction','per_joint_command_delay'],
            actual_physics_drive_targets_delay_verified=True,diagnostic_only=a.diagnostic)
        save('provenance.json',provenance);shutil.copy2(a.parameters,a.output/'pace_parameters.json')
        if a.validation:shutil.copy2(a.validation,a.output/'pace_replay_validation.json')
        dump_yaml(str(a.output/'params/env.yaml'),cfg);dump_yaml(str(a.output/'params/agent.yaml'),agent)
        export_deploy_cfg(env,str(a.output),policy_action_clip=agent.clip_actions)
        # The legacy exporter recognizes only exact ImplicitActuator class names.
        # Correct that metadata for our implicit subclass without modifying V2 export code.
        path=a.output/'params/deploy.yaml';export=yaml.safe_load(path.read_text())
        for group in export['actuators'].values():group['torque_model']='implicit_pd'
        export['command_delay_steps']={n:params['joints'][n.removeprefix('joint_')]['command_delay_steps'] for n in export['joint_names']}
        export['pace_parameters_sha256']=cfg.pace_parameters_sha256
        path.write_text(yaml.safe_dump(export,sort_keys=False))
        save('runtime.json',dict(pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]))
        print('[VERIFIED V4 SCRATCH] '+json.dumps(provenance),flush=True)
        runner.learn(num_learning_iterations=a.max_iterations,init_at_random_ep_len=True)
        assert all(torch.isfinite(t).all() for t in runner.alg.policy.state_dict().values())
        save('completed.json',dict(iteration=runner.current_learning_iteration,finite_model=True))
        if runner.writer:runner.writer.flush();runner.writer.close()
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        if a.output.exists():save('failure.json',dict(error=traceback.format_exc()))
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
