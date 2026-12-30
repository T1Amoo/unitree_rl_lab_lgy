"""Shared V6/V7 scratch trainer with frozen PACE parameters and checked contracts."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parameters',type=Path,required=True)
p.add_argument('--validation',type=Path,required=True)
p.add_argument('--baseline-parameters',type=Path,required=True)
p.add_argument('--baseline-validation',type=Path,required=True)
p.add_argument('--num_envs',type=int,default=4096)
p.add_argument('--max_iterations',type=int,default=50000)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--diagnostic',action='store_true')
p.add_argument('--experiment-version',choices=['v6','v7'],default='v6')
p.add_argument('--randomization-profile',choices=['v6','colleague'],default=None,
    help='colleague: contact friction .1..1.3 and independent legs/ankle-roll extra delays')
p.add_argument('--symmetry-mode',choices=['full','off'],default=None,
    help='off disables both PPO mirror data augmentation and mirror loss; environment rewards unchanged')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
a.randomization_profile=a.randomization_profile or ('colleague' if a.experiment_version=='v7' else 'v6')
a.symmetry_mode=a.symmetry_mode or ('off' if a.experiment_version=='v7' else 'full')
if a.experiment_version=='v7' and (a.randomization_profile!='colleague' or a.symmetry_mode!='off'):
    p.error('V7 requires colleague randomization and both mirror mechanisms disabled')
if a.output.exists():raise FileExistsError(a.output)
from validation import verify_inputs
admission=verify_inputs(a.parameters,a.validation,a.baseline_parameters,a.baseline_validation)
app=AppLauncher(a).app
import gymnasium as gym
import torch
import yaml
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
from pace_sim2real.utils import PaceDCMotor
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.body_env_cfg import W1196V6EnvCfg,apply_pace,verify_objectives,delay_randomization_contract,zero_bias_contract,configure_randomization
from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.agents import W1196V6PPORunnerCfg,configure_symmetry
from unitree_rl_lab.tasks.locomotion.robots.w1196_v7.body_env_cfg import W1196V7EnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v7.agents import W1196V7PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.agents import W1196V2PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True


def save(name,data):
    (a.output/name).write_text(json.dumps(data,indent=2)+'\n')


def main():
    a.output.mkdir(parents=True,exist_ok=False)
    is_v7=a.experiment_version=='v7'
    cfg=W1196V7EnvCfg() if is_v7 else W1196V6EnvCfg()
    agent=W1196V7PPORunnerCfg() if is_v7 else W1196V6PPORunnerCfg()
    reference=W1196V2PPORunnerCfg()
    configure_randomization(cfg,a.randomization_profile)
    configure_symmetry(agent,a.symmetry_mode)
    if not is_v7:
        if a.randomization_profile!='v6':agent.run_name+='_colleague_groups'
        if a.symmetry_mode!='full':agent.run_name+='_symmetry_off'
    params=apply_pace(cfg,a.parameters);assert verify_objectives(cfg)
    if not a.diagnostic:
        assert params['official_actuator_sha256']==hashlib.sha256(Path(inspect.getfile(PaceDCMotor)).read_bytes()).hexdigest()
        assert not params.get('diagnostic_only',False)
    assert agent.policy.to_dict()==reference.policy.to_dict()
    normalized_algorithm=agent.algorithm.copy()
    normalized_algorithm.symmetry_cfg=reference.algorithm.symmetry_cfg
    assert normalized_algorithm.to_dict()==reference.algorithm.to_dict()
    if a.symmetry_mode=='off':assert agent.algorithm.symmetry_cfg is None
    else:assert agent.algorithm.to_dict()==reference.algorithm.to_dict()
    for field in ('num_steps_per_env','clip_actions','obs_groups','save_interval'):assert getattr(agent,field)==getattr(reference,field)
    cfg.scene.num_envs=a.num_envs;cfg.seed=agent.seed=42;cfg.sim.device=agent.device=a.device
    agent.max_iterations=a.max_iterations
    task=f'Unitree-W1196-Velocity-{a.experiment_version.upper()}-PACE-DC'
    env=gym.make(task,cfg=cfg).unwrapped
    try:
        art=env.scene['robot'];names=art.joint_names
        assert len(art.actuators)==12
        assert all(type(act) is PaceDCMotor and not act.is_implicit_model for act in art.actuators.values())
        for field,attribute in [('armature','default_joint_armature'),('viscous_friction','default_joint_viscous_friction_coeff'),
                                ('static_dynamic_friction','default_joint_friction_coeff')]:
            expected=torch.tensor([params['joints'][n.removeprefix('joint_')][field] for n in names],device=env.device)
            torch.testing.assert_close(getattr(art.data,attribute)[0],expected,atol=1e-7,rtol=1e-5)
        env.reset()
        torch.testing.assert_close(art.data.joint_pos_target,art.data.joint_pos,rtol=0,atol=1e-7)
        bias=env._joint_zero_bias.clone()
        bias_ids=[names.index(n) for n in ('joint_L5','joint_R5')]
        unbiased_ids=[i for i in range(12) if i not in bias_ids]
        assert torch.count_nonzero(bias[:,unbiased_ids])==0
        assert bias[:,bias_ids].abs().max()<=.05
        if a.num_envs>=32:
            for j in bias_ids:assert bias[:,j].min()<0<bias[:,j].max()
            assert torch.any(bias[:,bias_ids[0]]!=bias[:,bias_ids[1]])
        policy_joint=cfg.observations.policy.joint_pos_rel.func(env)
        physical_joint=art.data.joint_pos-art.data.default_joint_pos
        torch.testing.assert_close(policy_joint,physical_joint+bias,atol=1e-7,rtol=0)
        torch.testing.assert_close(cfg.observations.critic.joint_pos_rel.func(env),physical_joint)
        action_term=env.action_manager.get_term('JointPositionAction')
        extra=env.pace_extra_delay.clone()
        assert extra.min()>=cfg.pace_extra_delay_steps[0] and extra.max()<=cfg.pace_extra_delay_steps[1]
        if a.num_envs>=32:assert extra.unique().numel()>1
        if a.randomization_profile=='colleague':
            assert extra.shape==(a.num_envs,2)
            if a.num_envs>=32:assert torch.any(extra[:,0]!=extra[:,1])
        delay_check={'contract':delay_randomization_contract(cfg),
                     'extra_histogram':torch.bincount(extra.flatten(),minlength=5).cpu().tolist(),
                     'extra_group_samples':env.pace_delay_sampler.extra[:32].cpu().tolist(),'joints':{}}
        for name,act in art.actuators.items():
            baseline=params['joints'][name]['command_delay_steps']
            joint_extra=env.pace_delay_sampler.for_joint(name)
            for buffer in act.delay_buffers.values():
                torch.testing.assert_close(buffer.time_lags,joint_extra+baseline,check_dtype=False)
                assert buffer.history_length>=baseline+cfg.pace_extra_delay_steps[1]
            delay_check['joints'][name]={'fitted_steps':baseline,
                'total_range_steps':[baseline+x for x in cfg.pace_extra_delay_steps],
                'observed_steps':sorted(act.delay_buffers['position'].time_lags.unique().cpu().tolist())}
        for act in art.actuators.values():act.reset(None)
        history=[]
        env_indices=torch.arange(a.num_envs,device=env.device)
        for step in range(16):
            action=torch.tensor([.008*step*(i+1)/12 for i in range(12)],device=env.device).expand(a.num_envs,-1)
            action_term.process_actions(action)
            encoder_target=action_term.processed_actions.clone()
            target=encoder_target-bias
            history.append(target.clone());q=art.data.joint_pos.clone();dq=art.data.joint_vel.clone()
            for _ in range(cfg.decimation):
                action_term.apply_actions()
                torch.testing.assert_close(art.data.joint_pos_target,target,atol=1e-7,rtol=0)
                torch.testing.assert_close(action_term.processed_actions,encoder_target)
            art.set_joint_velocity_target(torch.zeros_like(target));art.set_joint_effort_target(torch.zeros_like(target))
            env.scene.write_data_to_sim()
            for name,act in art.actuators.items():
                j=names.index('joint_'+name);lag=env.pace_delay_sampler.for_joint(name)+params['joints'][name]['command_delay_steps']
                for buffer in act.delay_buffers.values():
                    torch.testing.assert_close(buffer.time_lags,lag,check_dtype=False)
                delayed=torch.stack(history)[(step-lag).clamp_min(0),env_indices,j].unsqueeze(-1)
                expected=act.stiffness*(delayed-q[:,j:j+1])-act.damping*dq[:,j:j+1]
                torch.testing.assert_close(act.computed_effort,expected,atol=1e-4,rtol=1e-5)
                v=dq[:,j:j+1].clamp(-act._vel_at_effort_lim,act._vel_at_effort_lim)
                hi=torch.minimum(act.effort_limit,act._saturation_effort*(1-v/act.velocity_limit))
                lo=torch.maximum(-act.effort_limit,act._saturation_effort*(-1-v/act.velocity_limit))
                torch.testing.assert_close(act.applied_effort,torch.clamp(expected,lo,hi),atol=1e-4,rtol=1e-5)
                assert torch.count_nonzero(act.encoder_bias)==0
            env.sim.step(render=False);env.scene.update(env.physics_dt)
        env._reset_idx(torch.tensor([0],device=env.device))
        torch.testing.assert_close(art.data.joint_pos_target[0],art.data.joint_pos[0],rtol=0,atol=1e-7)
        torch.testing.assert_close(env.pace_extra_delay[1:],extra[1:])
        torch.testing.assert_close(env._joint_zero_bias[1:],bias[1:])
        for name,act in art.actuators.items():
            for buffer in act.delay_buffers.values():
                torch.testing.assert_close(buffer.time_lags,env.pace_delay_sampler.for_joint(name)+params['joints'][name]['command_delay_steps'],check_dtype=False)
        env.reset()
        if a.num_envs>=32:assert torch.any(env.pace_extra_delay!=extra)
        if a.num_envs>=32:assert torch.any(env._joint_zero_bias[:,bias_ids]!=bias[:,bias_ids])
        delay_check.update(command_history_and_dc_envelope=True,constant_within_episode=True,
                           partial_reset_isolation=True,resampled_on_reset=True,reset_pose_seeded=True)
        save('delay_randomization_verified.json',delay_check)
        save('zero_bias_verified.json',dict(contract=zero_bias_contract(),
            observed_ranges_rad={names[j]:[float(bias[:,j].min()),float(bias[:,j].max())] for j in bias_ids},
            only_L5_R5=True,independent_joint_samples=True,actor_observation_plus_bias=True,
            physical_target_minus_bias=True,no_repeated_substep_subtraction=True,
            critic_unbiased=True,partial_reset_isolation=True,resampled_on_reset=True,
            combined_bias_command_delay_dc_verified=True,pace_internal_bias_zero=True))
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        obs=wrapped.get_observations();assert obs['policy'].shape==(a.num_envs,705) and obs['critic'].shape==(a.num_envs,3735)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=str(a.output),device=a.device)
        if a.symmetry_mode=='off':assert runner.alg.symmetry is None
        else:
            assert runner.alg.symmetry['use_data_augmentation']
            assert runner.alg.symmetry['use_mirror_loss']
        symmetry_contract=dict(mode=a.symmetry_mode,data_augmentation=a.symmetry_mode=='full',
            mirror_loss=a.symmetry_mode=='full',mirror_loss_coeff=1. if a.symmetry_mode=='full' else 0.,
            environment_rewards_changed=False)
        save('alignment_verified.json',dict(randomization_profile=a.randomization_profile,
            static_friction_range=list(cfg.events.physics_material.params['static_friction_range']),
            dynamic_friction_range=list(cfg.events.physics_material.params['dynamic_friction_range']),
            rewards_equal_v2=True,other_ppo_options_equal_v2=True,symmetry=symmetry_contract,
            independent_delay_groups=a.randomization_profile=='colleague',
            runtime_symmetry_object_is_none=runner.alg.symmetry is None))
        assert not runner.alg.optimizer.state_dict()['state'] and runner.current_learning_iteration==0
        provenance=dict(task=task,experiment_version=a.experiment_version,initialization='random',loaded_checkpoint=None,
            optimizer_state_entries_at_start=0,initial_iteration=0,seed=42,num_envs=a.num_envs,target_iterations=a.max_iterations,
            parameters_sha256=cfg.pace_parameters_sha256,
            v2_v4_rewards_commands_curriculum_terminations_gait_unchanged=True,
            other_events_actions_observations_unchanged_except_paired_encoder_bias=a.randomization_profile=='v6',
            v2_v4_ppo_unchanged=a.symmetry_mode=='full',encoder_zero_bias=True,pace_internal_encoder_bias=False,
            randomization_profile=a.randomization_profile,symmetry=symmetry_contract,
            pd_and_numeric_effort_velocity_limits_unchanged=True,
            actuator_class=PaceDCMotor.__module__+'.'+PaceDCMotor.__name__,is_implicit_model=False,
            official_actuator_sha256=hashlib.sha256(Path(inspect.getfile(PaceDCMotor)).read_bytes()).hexdigest(),
            changed=['L4/R4/L6/R6 high-speed refitted PACE parameters','additive episode-wise command latency randomization','colleague L5/R5 paired encoder zero bias randomization']
                +(['contact friction 0.1..1.3','independent legs/ankle-roll additive delays'] if a.randomization_profile=='colleague' else [])
                +(['disable both PPO mirror augmentation and mirror loss'] if a.symmetry_mode=='off' else []),
            command_delay_randomization=delay_randomization_contract(cfg),
            encoder_zero_bias_randomization=zero_bias_contract(),
            reference_experiment='V6' if is_v7 else 'V5',parameter_validation_chain=admission,
            command_delay_and_dc_envelope_verified=True,reset_pose_seeding_verified=True,diagnostic_only=a.diagnostic)
        save('provenance.json',provenance);shutil.copy2(a.parameters,a.output/'pace_parameters.json')
        shutil.copy2(a.validation,a.output/'pace_replay_validation.json')
        shutil.copy2(a.baseline_parameters,a.output/'baseline_pace_parameters.json')
        shutil.copy2(a.baseline_validation,a.output/'baseline_pace_replay_validation.json')
        save('parameter_validation_chain.json',admission)
        dump_yaml(str(a.output/'params/env.yaml'),cfg);dump_yaml(str(a.output/'params/agent.yaml'),agent)
        export_deploy_cfg(env,str(a.output),policy_action_clip=agent.clip_actions)
        path=a.output/'params/deploy.yaml';export=yaml.safe_load(path.read_text())
        for name,group in export['actuators'].items():
            group['torque_model']='dc_motor'
            lag=params['joints'][name]['command_delay_steps'];group['delay']=[lag+x for x in cfg.pace_extra_delay_steps]
        export['command_delay_steps']={n:params['joints'][n.removeprefix('joint_')]['command_delay_steps'] for n in export['joint_names']}
        export['pace_parameters_sha256']=cfg.pace_parameters_sha256;export['pace_model']='official_pace_dc_v0.2.0'
        export['command_delay_randomization']=delay_randomization_contract(cfg)
        export['encoder_zero_bias_randomization']=zero_bias_contract()
        export['encoder_zero_bias']=False  # No additional fixed compensation on hardware.
        export['sim2sim_delay_default']='fitted_nominal_without_extra'
        export['sim2sim_zero_bias_default']='zero'
        export['delay_mode']='command';path.write_text(yaml.safe_dump(export,sort_keys=False))
        save('runtime.json',dict(pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]))
        print(f'[VERIFIED {a.experiment_version.upper()} HIGH-SPEED PACE SCRATCH] '+json.dumps(provenance),flush=True)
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
